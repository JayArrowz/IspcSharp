"""Screen workgroup widths and packet scheduling in an isolated timestamp build."""
import csv
import filecmp
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import trial

run = ROOT / "target/tuning"
out = run / "target"
shaders = ROOT / "native/Shaders"
variants = {"direct": (128, []), "stagger": (128, ["-DINTERLEAVE"]),
            "narrow": (64, ["-DINTERLEAVE"]), "wide": (256, ["-DINTERLEAVE"]),
            "skip": (128, ["-DINTERLEAVE", "-DSKIP_EMPTY"]),
            "fused": (256, ["-DINTERLEAVE", "-DSKIP_EMPTY"])}


def build():
    out.mkdir(parents=True, exist_ok=True)
    for name in ("classes", "resident-classes", "cp"):
        path = out / name
        if not path.exists():
            path.symlink_to(ROOT / "target" / name)
    for variant, (width, options) in variants.items():
        for kind in ("players", "npcs"):
            module = out / f"{variant}_{kind}.spv"
            subprocess.run(["glslc", "--target-env=vulkan1.3", "-O", "-DRESIDENT", "-DISPC_FULL32",
                            f"-DISPC_GROUP_SIZE={width}", *options, "-I", ROOT.parents[1] / "src/IspcSharp.Vulkan/Shaders",
                            shaders / f"{kind}.comp", "-o", module], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
    subprocess.run(["dotnet", "publish", "native/Visibility.csproj", "-c", "Release", "-r", "linux-x64",
                    "-m:1", "-p:UseSharedCompilation=false", "-p:IncludeResident=true", "-p:GpuTiming=true",
                    "-p:ShaderStudy=true", "-o", out / "aot"], cwd=ROOT, check=True)


def measure():
    with (run / "widths.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["pair", "variant", "scenario", "player_ns", "npc_ns"])
        for pair in (1, 2):
            for variant in (variants if pair == 1 else reversed(variants)):
                os.environ["RSPROT_STUDY"] = variant
                for group, scene in [(256, "full"), (25, "churn")]:
                    trial(out, [8], "ResidentSerial", group, scene, 192, 64, root=run)
                    stock = ROOT / "target" / ("resident-full" if scene == "full" else "resident") / "1/RSProt"
                    for suffix in (".bin", "-end.bin"):
                        name = f"{group}-{scene}{suffix}"
                        if not filecmp.cmp(stock / name, out / name, shallow=False):
                            raise ValueError(f"{variant} packet mismatch")
                    with (out / "pipeline-profile.csv").open() as profile:
                        rows = list(csv.DictReader(profile))
                    medians = []
                    for stage in ("0", "1"):
                        measured = [int(r["dispatch_ns"]) for r in rows
                                    if r["stage"] == stage and 213 <= int(r["tick"]) < 277]
                        if len(measured) != 64:
                            raise ValueError("Missing timestamp samples")
                        medians.append(median(measured))
                    print(pair, variant, scene, *medians, flush=True)
                    writer.writerow([pair, variant, scene, *medians])
                    f.flush()


if __name__ == "__main__":
    build()
    measure()
