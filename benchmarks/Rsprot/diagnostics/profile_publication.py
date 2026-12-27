"""Time the Kotlin side of the resident path without instrumenting normal runs."""
import argparse
import csv
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import trial

RUN = ROOT / "target/publication"
OUT = RUN / "target"
SRC = RUN / "sources"


def amend(name, needle, text, count=1):
    path = SRC / (name + ".kt")
    source = path.read_text()
    if source.count(needle) != count:
        raise ValueError(f"Unexpected {name} overlay for {needle}")
    path.write_text(source.replace(needle, text))


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    for name in ["classes", "cp", "aot"]:
        link = OUT / name
        if not link.exists():
            link.symlink_to(ROOT / "target/resident-run/target" / name)
    for path in (ROOT / "target/resident-overlay").glob("*.kt"):
        SRC.mkdir(exist_ok=True)
        shutil.copyfile(path, SRC / path.name)
    (SRC / "Probe.kt").write_text("""package bench
internal object Probe {
    private val data = LongArray(600 * 6)
    private var cursor = 0
    fun mark() { data[cursor++] = System.nanoTime() }
    fun save() {
        check(cursor == 285 * 12)
        java.io.File("target/boundaries.csv").bufferedWriter().use { out ->
            for (i in 0 until cursor step 6)
                out.appendLine((0..4).joinToString(",") { (data[i + it + 1] - data[i + it]).toString() })
        }
    }
}
""")
    mark = "        bench.Probe.mark()\n"
    for phase, kind in enumerate(["player", "npc"]):
        start = f"    fun {kind}s(t: Int, dump: DataOutputStream?): Int {{\n"
        amend("Bench", start, start + mark)
        protocol = kind.capitalize() + "InfoProtocol"
        submit = f"        bench.Resident.submit({phase})\n"
        amend(protocol, submit, mark + submit + mark)
        finish = "postUpdate()" if phase == 0 else "afterUpdate()"
        publish = f"        execute {{\n            publishResident()\n            {finish}\n        }}\n"
        amend(protocol, publish, publish + mark)
        update = f"        protocols.{kind}InfoProtocol.update()\n"
        amend("Bench", update, update + mark)
    amend("Bench", "        return bytes", mark + "        return bytes", 2)
    amend("Bench", "    ViewerWorker.close()", "    bench.Probe.save()\n    ViewerWorker.close()")
    model, = [p for p in (OUT / "cp").read_text().split(os.pathsep) if "/osrs-243-model/" in p]
    subprocess.run(["mvn", "-q", "-Dkotlin.compiler.daemon=false", "-Poverlay", f"-Dmodel={model}",
                    f"-Dsources={SRC.relative_to(ROOT)}", f"-Dclasses={(OUT / 'resident-classes').relative_to(ROOT)}",
                    "compile"], cwd=ROOT, check=True)


def run(cpu):
    with (RUN / "profile.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("engine tick phase mutations_ns submit_ns publish_ns post_ns release_ns".split())
        for engine in ("ResidentSerial", "Resident"):
            record = OUT / "boundaries.csv"
            record.unlink(missing_ok=True)
            trial(OUT, [cpu], engine, 256, "full", 192, 64, root=RUN)
            for suffix in (".bin", "-end.bin"):
                name = "256-full" + suffix
                if not filecmp.cmp(OUT / name, ROOT / "target/resident-full/1/RSProt" / name, shallow=False):
                    raise ValueError("Stock mismatch")
            with record.open() as data:
                rows = list(csv.reader(data))
            if len(rows) != 570:
                raise ValueError("Missing boundaries")
            for i in range(213, 277):
                for j, phase in enumerate(("players", "npcs")):
                    writer.writerow([engine, i - 21, phase, *rows[2 * i + j]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    build()
    run(args.cpu)
