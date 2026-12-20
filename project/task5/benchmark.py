"""One graph and query per worker. Only sparse computation and slicing are timed."""

import csv
import hashlib
import itertools
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median

import numpy as np

from project.adjacency_matrix_fa import AdjacencyMatrixFA, tensor_matrix
from project.msbfs_rpq import bfs_matrix
from project.task2 import regex_to_dfa

from .data import CACHE, TEMPLATES, load

RATES = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1)
SEED = 67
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


def sample_file(population, k, seed):
    return CACHE / f"sample-{population}-{k}-{seed}.npy"


def generate_samples(population, sizes, seed):
    # Import FLPQ once per candidate set. Each size still uses one independent call.
    missing = [
        k
        for k in sizes
        if k < population and not sample_file(population, k, seed).exists()
    ]
    if missing:
        interpreter = Path(".cache/flpq") / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        subprocess.run(
            [
                str(interpreter),
                "project/task5/sources.py",
                str(population),
                str(seed),
                str(CACHE),
                *map(str, missing),
            ],
            check=True,
        )


def sources(population, k, seed):
    """Sample original ranks in the FLPQ environment outside timed sections."""
    if k == population:
        return np.arange(k, dtype=np.int32)
    path = sample_file(population, k, seed)
    if not path.exists():
        generate_samples(population, [k], seed)
    ranks = np.load(path)
    if (
        len(ranks) != k
        or ranks[0] < 0
        or ranks[-1] >= population
        or np.any(ranks[1:] <= ranks[:-1])
    ):
        raise ValueError(f"Bad sample: {path}")
    return ranks


def sizes_for(total, pilot):
    if pilot:
        return sorted({1, total})
    return sorted({1, *(max(1, int(total * p)) for p in RATES)})


def cache_inputs(name, q, pilot):
    """Run the FLPQ generator before holding the reference or graph in RAM."""
    with (CACHE / "graphs.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["graph"] == name)
    n = int(row["vertices"])
    eligible = int(row["eligible_a" if q == 3 else "eligible_ab"])
    for total in (n, eligible):
        sizes = sizes_for(total, pilot)
        needed = set(sizes)
        if total == n:
            needed.add(max(1, n // 100))
        if not pilot:
            needed.update(
                (a + b) // 2 for a, b in itertools.pairwise(sizes) if b - a > 1
            )
        generate_samples(total, sorted(needed), SEED)


def timed(fn):
    import psutil

    # Sample outside the clock. The parent enforces the memory limit.
    process = psutil.Process()
    before = process.memory_info().rss
    start = time.perf_counter_ns()
    answer = fn()
    elapsed = time.perf_counter_ns() - start
    return answer, elapsed, max(before, process.memory_info().rss)


def reserve(total):
    return min(3 * 2**30, total // 4)


SCIPY = ("csr", "csc")
GB = ("gb-csr", "gb-csc", "gb-hypercsr", "gb-hypercsc")
FORMATS = SCIPY + GB
LAYOUTS = (
    *itertools.product(SCIPY, repeat=2),
    *itertools.product(GB, repeat=2),
)


def prepare(csr, fmt):
    if fmt in SCIPY:
        return {k: m.asformat(fmt) for k, m in csr.items()}
    from . import graphblas_rpq as gb

    return gb.convert(csr, fmt[3:])


def benchmark(directory, name, q, pilot):
    from . import graphblas_rpq as gb

    n, csr = load(name)
    dfa = AdjacencyMatrixFA(regex_to_dfa(TEMPLATES[q - 1]))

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
            if fmt in GB:
                answer = gb.gb.io.to_scipy_sparse(answer, format="csr")
            if answer.shape != expected.shape or (answer != expected).nnz:
                raise ValueError(f"Different RPQ results: {key}")
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow(
                    [name, q, *key, len(values), ns, rss, answer.nnz, productive]
                )
            values.append(ns)
            del answer
        return median(values)

    def tensor(fmt):
        if fmt in GB:
            return gb.tensor(dfa, graph, n, fmt[3:])
        return tensor_matrix(dfa, graph, n, fmt)

    profile = {"squares": 0, "closure_nnz": 0, "depth": 0, "peak_front": 0}
    reference = tensor_matrix(dfa, csr, n, profile=profile)
    productive = np.count_nonzero(np.diff(reference.indptr))

    profiles = directory / "profiles.json"
    previous = json.loads(profiles.read_text()) if profiles.exists() else {}
    job = f"{name} Q{q}"
    edges = sum(m.nnz for m in csr.values())
    if not pilot:
        check = bfs_matrix(dfa, csr, n, np.arange(n, dtype=np.int32), profile=profile)
        if (reference != check).nnz:
            raise ValueError("Profile mismatch")
        del check
    reference.sort_indices()
    digest = hashlib.sha256(reference.indptr)
    digest.update(reference.indices)
    profile.update(
        answer_sha256=digest.hexdigest(),
        vertices=n,
        pairs=reference.nnz,
        edges=edges,
        productive=int(productive),
    )
    previous[job] = profile
    tmp = profiles.with_suffix(".tmp")
    tmp.write_text(json.dumps(previous, indent=2, default=int))
    tmp.replace(profiles)

    all_times = {}
    for fmt in FORMATS:
        graph = prepare(csr, fmt)
        all_times[fmt] = measure(
            "format",
            "all",
            n,
            SEED,
            "tensor",
            fmt,
            "-",
            lambda fmt=fmt: tensor(fmt),
            reference,
        )
        del graph
    best = min(all_times, key=all_times.get)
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

    def bfs(fmt, front, starts):
        if fmt in GB:
            return gb.bfs(dfa, graph, n, starts, front[3:])
        return bfs_matrix(dfa, graph, n, starts, fmt, front)

    scores = {}
    for k in [max(1, n // 100), n]:
        starts, expected = inputs("uniform", k, SEED)
        for fmt, front in LAYOUTS:
            graph = prepare(csr, fmt)
            value = measure(
                "format",
                "uniform",
                k,
                SEED,
                "bfs",
                fmt,
                front,
                lambda fmt=fmt, front=front, starts=starts: bfs(fmt, front, starts),
                expected,
            )
            scores[fmt, front] = scores.get((fmt, front), 1) * value
            del graph
    fmt, front = min(scores, key=scores.get)
    del expected, starts
    graph = prepare(csr, fmt)
    complete = prepare({"result": reference}, best)["result"]

    def filtered(starts):
        if best in SCIPY:
            return complete[starts, :]
        result = gb.empty(len(starts), n, best[3:])
        result << complete[starts, :]
        return result

    for pop, total in [("uniform", n), ("eligible", len(eligible))]:

        def compare(k, pop=pop):
            starts, expected = inputs(pop, k, SEED)
            filtering = measure(
                "scale",
                pop,
                k,
                SEED,
                "filter",
                best,
                "-",
                lambda: filtered(starts),
                expected,
            )
            # Reuse the two uniform measurements from the format stage.
            stage = (
                "format" if pop == "uniform" and k in (max(1, n // 100), n) else "scale"
            )
            direct = measure(
                stage,
                pop,
                k,
                SEED,
                "bfs",
                fmt,
                front,
                lambda: bfs(fmt, front, starts),
                expected,
            )
            return direct / (all_times[best] + filtering) - 1

        sizes = sizes_for(total, pilot)
        differences = [compare(k) for k in sizes]
        if not pilot:
            for i, (l, r) in enumerate(itertools.pairwise(differences)):
                if l * r < 0 and sizes[i + 1] - sizes[i] > 1:
                    compare((sizes[i] + sizes[i + 1]) // 2)
    return reference.nnz
