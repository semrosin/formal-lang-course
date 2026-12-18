"""Run from the repository root with python -m project.task5."""

import argparse
import csv
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
logging.disable(logging.INFO)
import psutil

from .benchmark import FIELDS, RATES, SEEDS, benchmark
from .data import CACHE, LABELS, TEMPLATES

ROOT = Path("experiments/task5")
LIMIT = 12 * 2**30
RESERVE = 3 * 2**30


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def monitor(args):
    with subprocess.Popen(args) as child:
        proc = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                if (
                    sum(
                        p.memory_info().rss
                        for p in [proc, *proc.children(recursive=True)]
                    )
                    > LIMIT
                    or psutil.virtual_memory().available < RESERVE
                ):
                    raise MemoryError("Memory guard triggered")
                time.sleep(0.1)
        except psutil.NoSuchProcess:
            child.wait()
        finally:
            if child.poll() is None:
                for descendant in proc.children(recursive=True):
                    descendant.kill()
                child.kill()
        if child.returncode:
            raise RuntimeError(f"Worker exited with {child.returncode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "status", "worker"])
    parser.add_argument("--profile", choices=["full", "pilot"], default="full")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph", choices=LABELS)
    parser.add_argument("--query", type=int, choices=range(1, 5))
    a = parser.parse_args()
    pilot = a.profile == "pilot"
    folder = ROOT / ("pilot" if pilot else "results")
    config = folder / "config.json"
    state = (
        json.loads(config.read_text())
        if config.exists()
        else {"profile": a.profile, "seeds": SEEDS, "rates": RATES, "done": []}
    )
    if a.command == "status":
        print(f"{len(state['done'])}/36 complete")
        if (folder / "run.log").exists():
            print((folder / "run.log").read_text().splitlines()[-1])
        return
    if a.command == "worker":
        pairs = benchmark(folder, a.graph, a.query, pilot)
        print(f"{a.graph} Q{a.query}: {pairs} pairs", flush=True)
        return
    if not (CACHE / "graphs.csv").exists():
        parser.error("Run scripts/setup_task5.ps1 first")
    if config.exists() and not a.resume:
        parser.error("Use --resume to continue")
    folder.mkdir(parents=True, exist_ok=True)
    queries = {
        g: [
            s.replace("a", "{0}").replace("b", "{1}").format(*labels) for s in TEMPLATES
        ]
        for g, labels in LABELS.items()
    }
    if not config.exists():
        save(folder / "queries.json", queries)
        shutil.copyfile(CACHE / "graphs.csv", folder / "graphs.csv")
        cpu = platform.processor()
        if os.name == "nt":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        save(
            folder / "environment.json",
            {
                "cpu": cpu,
                "os": platform.platform(),
                "ram": psutil.virtual_memory().total,
                "python": sys.version,
                "versions": {
                    p: version(p)
                    for p in ["numpy", "scipy", "pyformlang", "cfpq-data", "psutil"]
                },
                "flpq_data": "6.3.0",
            },
        )
        for file, header in [("measurements", FIELDS), ("failures", ["job", "error"])]:
            (folder / (file + ".csv")).write_text(",".join(header) + "\n")
        save(config, state)
    elif queries != json.loads((folder / "queries.json").read_text()):
        parser.error("Query configuration changed")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with (folder / "run.log").open("a") as out:
            print(line, file=out)

    for name in LABELS:
        for q in range(1, 5):
            job = f"{name} Q{q}"
            if job in state["done"]:
                continue
            log(f"{len(state['done'])}/36 starting {job}")
            try:
                monitor(
                    [
                        sys.executable,
                        "-m",
                        "project.task5",
                        "worker",
                        "--profile",
                        a.profile,
                        "--graph",
                        name,
                        "--query",
                        str(q),
                    ]
                )
            except (RuntimeError, MemoryError) as error:
                with (folder / "failures.csv").open("a", newline="") as out:
                    csv.writer(out).writerow([job, str(error)])
                log(f"{job} failed: {error}")
                raise
            state["done"].append(job)
            save(config, state)
    log("36/36 complete")


if __name__ == "__main__":
    main()
