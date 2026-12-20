"""Run from the repository root with python -m project.task5."""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import suppress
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

from .benchmark import FIELDS, RATES, REPEATS, SEED, benchmark, cache_inputs, reserve
from .data import CACHE, LABELS, TEMPLATES

ROOT = Path("experiments/task5")
LIMIT = 12 * 2**30
RESERVE = reserve(psutil.virtual_memory().total)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def monitor(args):
    with subprocess.Popen(args) as child:
        proc = psutil.Process(child.pid)
        swap_start = psutil.swap_memory()
        peak_rss = 0
        try:
            while child.poll() is None:
                rss = proc.memory_info().rss
                peak_rss = max(peak_rss, rss)
                if rss > LIMIT or psutil.virtual_memory().available < RESERVE:
                    raise MemoryError("Memory guard triggered")
                time.sleep(0.1)
        except psutil.NoSuchProcess:
            child.wait()
        finally:
            if child.poll() is None:
                for descendant in proc.children(recursive=True):
                    with suppress(psutil.NoSuchProcess):
                        descendant.kill()
                child.kill()
        if child.returncode:
            raise RuntimeError(f"Worker exited with {child.returncode}")
        swap_end = psutil.swap_memory()
        return {
            "sampled_peak_rss": peak_rss,
            "system_swap_in": swap_end.sin - swap_start.sin,
            "system_swap_out": swap_end.sout - swap_start.sout,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "status", "worker"])
    parser.add_argument("--profile", choices=["full", "pilot"], default="full")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph", choices=LABELS)
    parser.add_argument("--query", type=int, choices=range(1, 5))
    a = parser.parse_args()
    pilot = a.profile == "pilot"
    folder = ROOT / ("pilot-v5" if pilot else "results-v5")
    config = folder / "config.json"
    state = (
        json.loads(config.read_text())
        if config.exists()
        else {"profile": a.profile, "seed": SEED, "rates": RATES, "done": []}
    )
    if a.command == "status":
        print(f"{len(state['done'])}/36 complete")
        if (folder / "run.log").exists():
            print((folder / "run.log").read_text().splitlines()[-1])
        return
    if a.command == "worker":
        cache_inputs(a.graph, a.query, pilot)
        pairs = benchmark(folder, a.graph, a.query, pilot)
        print(f"{a.graph} Q{a.query}: {pairs} pairs", flush=True)
        return
    if not (CACHE / "graphs.csv").exists():
        parser.error("Prepare the graphs with python -m project.task5.data first")
    if config.exists() and not a.resume:
        parser.error("Use --resume to continue")
    folder.mkdir(parents=True, exist_ok=True)
    queries = {
        g: [
            s.replace("a", "{0}").replace("b", "{1}").format(*labels) for s in TEMPLATES
        ]
        for g, labels in LABELS.items()
    }
    definition = {
        "version": 5,
        "reserve_bytes": RESERVE,
        "graphblas_threads": 8,
        "scipy_threads": 1,
        "host": platform.node(),
        "repeats": 1 if pilot else REPEATS,
        "graphs_sha256": hashlib.sha256(
            (CACHE / "graphs.csv").read_bytes()
        ).hexdigest(),
        "seed": SEED,
        "rates": list(RATES),
    }
    if config.exists() and any(state.get(k) != v for k, v in definition.items()):
        parser.error("Protocol or data changed. Use a fresh results directory.")
    state.update(definition)
    if not config.exists():
        save(folder / "queries.json", queries)
        shutil.copyfile(CACHE / "graphs.csv", folder / "graphs.csv")
        cpu = platform.processor()
        if Path("/proc/cpuinfo").exists():
            cpu = next(
                (
                    x.split(":", 1)[1].strip()
                    for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith("model name")
                ),
                cpu,
            )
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
                "available_at_start": psutil.virtual_memory().available,
                "ram": psutil.virtual_memory().total,
                "python": sys.version,
                "versions": {
                    p: version(p)
                    for p in [
                        "numpy",
                        "scipy",
                        "pyformlang",
                        "cfpq-data",
                        "psutil",
                        "python-graphblas",
                        "suitesparse-graphblas",
                    ]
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

    for name in [a.graph] if a.graph else LABELS:
        for q in [a.query] if a.query else range(1, 5):
            job = f"{name} Q{q}"
            if job in state["done"]:
                continue
            save(
                folder / "load.json",
                {
                    **(
                        json.loads((folder / "load.json").read_text())
                        if (folder / "load.json").exists()
                        else {}
                    ),
                    job: {
                        "cpu_percent_before": psutil.cpu_percent(interval=1),
                        "available": psutil.virtual_memory().available,
                    },
                },
            )
            log(f"{len(state['done'])}/36 starting {job}")
            try:
                resources = monitor(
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
                if (
                    isinstance(error, MemoryError)
                    and psutil.virtual_memory().available >= RESERVE
                ):
                    continue
                raise
            load = json.loads((folder / "load.json").read_text())
            load[job].update(resources)
            save(folder / "load.json", load)
            state["done"].append(job)
            save(config, state)
    if a.graph or a.query:
        requested = {
            f"{g} Q{q}"
            for g in ([a.graph] if a.graph else LABELS)
            for q in ([a.query] if a.query else range(1, 5))
        }
        if not requested.issubset(state["done"]):
            raise SystemExit(1)
        return
    if len(state["done"]) != 36:
        log("Partial results. Check failures.csv before retrying.")
        raise SystemExit(1)
    log("36/36 complete")


if __name__ == "__main__":
    main()
