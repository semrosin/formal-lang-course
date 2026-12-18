"""One graph and query per worker. Only sparse computation and slicing are timed."""

import csv
import itertools
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median
from threading import Event, Thread

import numpy as np

from project.adjacency_matrix_fa import AdjacencyMatrixFA, tensor_matrix
from project.msbfs_rpq import bfs_matrix
from project.task2 import regex_to_dfa

from .data import CACHE, TEMPLATES, load

RATES = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1)
SEEDS = (42, 137, 2026)
FIELDS = [
    "graph",
    "query",
    "stage",
    "population",
    "size",
    "seed",
    "algorithm",
    "matrix",
    "frontier",
    "repeat",
    "ns",
    "rss_bytes",
    "pairs",
    "productive",
]


REPEATS = 40


def sources(population, k, seed):
    """Sample original ranks in the FLPQ environment outside timed sections."""
    if k == population:
        return np.arange(k, dtype=np.int32)
    path = CACHE / f"sample-{population}-{k}-{seed}.npy"
    if not path.exists():
        interpreter = Path(".cache/flpq") / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        subprocess.run(
            [
                str(interpreter),
                "project/task5/sources.py",
                str(population),
                str(k),
                str(seed),
                str(path),
            ],
            check=True,
        )
    ranks = np.load(path)
    if (
        len(ranks) != k
        or ranks[0] < 0
        or ranks[-1] >= population
        or np.any(ranks[1:] <= ranks[:-1])
    ):
        raise ValueError(f"Bad sample: {path}")
    return ranks


def timed(fn):
    import psutil

    process = psutil.Process()
    peak = [process.memory_info().rss]
    done = Event()

    def observe():
        while not done.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = Thread(target=observe)
    monitor.start()
    try:
        start = time.perf_counter_ns()
        answer = fn()
        elapsed = time.perf_counter_ns() - start
        peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        done.set()
        monitor.join()
    return answer, elapsed, peak[0]


def benchmark(directory, name, q, pilot):
    n, csr = load(name)
    dfa = AdjacencyMatrixFA(regex_to_dfa(TEMPLATES[q - 1]))
    graphs = {"csr": csr, "csc": {k: m.tocsc() for k, m in csr.items()}}
    path = directory / "measurements.csv"
    records = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["graph"] == name and int(row["query"]) == q:
                key = tuple(row[f] for f in FIELDS[2:9])
                values = records.setdefault(key, [])
                if int(row["repeat"]) != len(values):
                    raise ValueError(f"Bad checkpoint: {key}")
                values.append(int(row["ns"]))

    def measure(stage, pop, k, seed, algo, fmt, front, fn, expected):
        key = tuple(map(str, (stage, pop, k, seed, algo, fmt, front)))
        values = records.setdefault(key, [])
        target = 1 if pilot else REPEATS
        if not pilot and len(values) < target:
            fn()
        while len(values) < target:
            answer, ns, rss = timed(fn)
            if (answer != expected).nnz:
                raise ValueError(f"Different RPQ results: {key}")
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow(
                    [name, q, *key, len(values), ns, rss, answer.nnz, productive]
                )
            values.append(ns)
            del answer
        return median(values)

    def tensor(fmt):
        return tensor_matrix(dfa, graphs[fmt], n, fmt)

    profile = {"squares": 0, "closure_nnz": 0, "depth": 0, "peak_front": 0}
    reference = tensor_matrix(dfa, csr, n, profile=profile)
    productive = np.count_nonzero(np.diff(reference.indptr))
    if not productive:
        raise ValueError(f"{name} Q{q} has no matches")
    if not pilot:
        check = bfs_matrix(dfa, csr, n, np.arange(n, dtype=np.int32), profile=profile)
        if (reference != check).nnz:
            raise ValueError("Profile mismatch")
        del check
        profile.update(
            vertices=n,
            pairs=reference.nnz,
            edges=sum(m.nnz for m in csr.values()),
            productive=int(productive),
        )
        profiles = directory / "profiles.json"
        previous = json.loads(profiles.read_text()) if profiles.exists() else {}
        previous[f"{name} Q{q}"] = profile
        tmp = profiles.with_suffix(".tmp")
        tmp.write_text(json.dumps(previous, indent=2, default=int))
        tmp.replace(profiles)
    formats = ("csr", "csc")
    all_times = {
        fmt: measure(
            "format",
            "all",
            n,
            0,
            "tensor",
            fmt,
            "-",
            lambda fmt=fmt: tensor(fmt),
            reference,
        )
        for fmt in formats
    }
    best = min(all_times, key=all_times.get)
    complete = reference.asformat(best)
    eligible = np.flatnonzero(
        np.diff(csr["a"].indptr)
        if q == 3
        else np.diff(csr["a"].indptr) + np.diff(csr["b"].indptr)
    ).astype(np.int32)

    def inputs(pop, k, seed):
        nonlocal productive
        ranks = sources(len(eligible) if pop == "eligible" else n, k, seed)
        starts = eligible[ranks] if pop == "eligible" else ranks
        if len(starts) != k:
            raise ValueError("Source count changed")
        expected = reference if k == n else reference[starts, :]
        productive = int(np.count_nonzero(np.diff(expected.indptr)))
        return starts, expected

    def bfs(fmt, front):
        return bfs_matrix(dfa, graphs[fmt], n, starts, fmt, front)

    scores = {}
    for k in [max(1, n // 100)] if pilot else [max(1, n // 100), n]:
        starts, expected = inputs("uniform", k, 42)
        for fmt in formats:
            for front in formats:
                value = measure(
                    "format",
                    "uniform",
                    k,
                    42,
                    "bfs",
                    fmt,
                    front,
                    lambda fmt=fmt, front=front: bfs(fmt, front),
                    expected,
                )
                scores[fmt, front] = scores.get((fmt, front), 1) * value
    fmt, front = min(scores, key=scores.get)
    for pop, total in [("uniform", n), ("eligible", len(eligible))]:

        def compare(k, pop=pop, total=total):
            nonlocal starts
            margins = []
            for seed in SEEDS[:1] if pilot or k == total else SEEDS:
                starts, expected = inputs(pop, k, seed)
                filtering = measure(
                    "scale",
                    pop,
                    k,
                    seed,
                    "filter",
                    best,
                    "-",
                    lambda starts=starts: complete[starts, :],
                    expected,
                )
                direct = measure(
                    "scale",
                    pop,
                    k,
                    seed,
                    "bfs",
                    fmt,
                    front,
                    lambda fmt=fmt, front=front: bfs(fmt, front),
                    expected,
                )
                margins.append(direct / (all_times[best] + filtering) - 1)
            return median(margins)

        sizes = sorted(
            {1, total} if pilot else {1, *(max(1, int(total * p)) for p in RATES)}
        )
        differences = [compare(k) for k in sizes]
        if not pilot:
            for i, (l, r) in enumerate(itertools.pairwise(differences)):
                if l * r < 0 and sizes[i + 1] - sizes[i] > 1:
                    compare((sizes[i] + sizes[i + 1]) // 2)
    return reference.nnz
