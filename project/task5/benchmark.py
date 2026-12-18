"""One graph and query per worker. Only sparse computation and slicing are timed."""

import csv
import hashlib
import itertools
import time
from statistics import mean, median, stdev
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
from cfpq_data import generate_multiple_source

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
]


def sample(population, k, seed):
    """Sample ranks uniformly in bounded chunks using the course generator."""
    if k == population:
        return np.arange(k, dtype=np.int32)
    if k > population // 2:
        keep = np.ones(population, bool)
        keep[sample(population, population - k, seed)] = False
        return np.flatnonzero(keep).astype(np.int32)
    rng = np.random.default_rng(seed)
    result = np.empty(k, dtype=np.int32)
    left = k
    for start in range(0, population, 500000):
        width = min(500000, population - start)
        take = int(rng.hypergeometric(left, population - start - left, width))
        if take:
            view = SimpleNamespace(
                nodes=range(start, start + width),
                number_of_nodes=lambda width=width: width,
            )
            result[k - left : k - left + take] = np.fromiter(
                generate_multiple_source(view, take, seed=seed + start),
                dtype=np.int32,
                count=take,
            )
        left -= take
        if not left:
            break
    result.sort()
    return result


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
    n, ids, csr = load(name)
    width = len(ids)
    mapping = hashlib.sha256(ids).hexdigest()[:16]
    dfa = AdjacencyMatrixFA(regex_to_dfa(TEMPLATES[q - 1]))
    graphs = {"csr": csr, "csc": {k: m.tocsc() for k, m in csr.items()}}
    path = directory / "measurements.csv"
    records = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["graph"] == name and int(row["query"]) == q:
                key = tuple(row[f] for f in FIELDS[2:9])
                records.setdefault(key, []).append(int(row["ns"]))

    def measure(stage, pop, k, seed, algo, fmt, front, fn, expected, extra=False):
        key = tuple(map(str, (stage, pop, k, seed, algo, fmt, front)))
        values = records.setdefault(key, [])
        target = 1 if pilot else 5
        if extra and not pilot:
            target = 10
        warmed = False
        while len(values) < target or (
            not pilot
            and len(values) < 30
            and stdev(values) / mean(values) > 0.1
            and sum(values) < 15e9
        ):
            if not warmed and not pilot:
                fn()
                warmed = True
            answer, ns, rss = timed(fn)
            if (answer != expected).nnz:
                raise ValueError(f"Different RPQ results: {key}")
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow(
                    [name, q, *key, len(values), ns, rss, answer.nnz]
                )
            values.append(ns)
            del answer
        return median(values)

    def tensor(fmt):
        return tensor_matrix(dfa, graphs[fmt], width, fmt)

    reference = tensor("csr")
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
        csr["b"].getnnz(axis=1)
        if q == 3
        else csr["a"].getnnz(axis=1) + csr["b"].getnnz(axis=1)
    )

    def sources(pop, k, seed):
        if pop == "eligible":
            return eligible[sample(len(eligible), k, seed)]
        if k == n:
            return np.arange(width, dtype=np.int32)
        # Uniform starts depend on the graph, never on the query.
        cache = CACHE / f"{name}-{mapping}-{n}-{k}-{seed}.npy"
        if n > 1000000 and cache.exists():
            return np.load(cache)
        chosen = sample(n, k, seed)
        positions = np.searchsorted(ids, chosen)
        valid = positions < width
        positions = positions[valid]
        selected = positions[ids[positions] == chosen[valid]].astype(np.int32)
        if n > 1000000:
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, selected)
            tmp.replace(cache)
        return selected

    def bfs(fmt, front):
        return bfs_matrix(dfa, graphs[fmt], width, starts, fmt, front)

    scores = {}
    for k in [max(1, n // 100)] if pilot else [max(1, n // 100), n]:
        starts = sources("uniform", k, 42)
        expected = reference[starts, :]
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
                starts = sources(pop, k, seed)
                expected = reference[starts, :]

                def pair(extra, seed=seed, expected=expected, starts=starts):
                    filtering = measure(
                        "scale",
                        pop,
                        k,
                        seed,
                        "filter",
                        best,
                        "-",
                        lambda: complete[starts, :],
                        expected,
                        extra,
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
                        extra,
                    )
                    return direct / (all_times[best] + filtering)

                ratio = pair(False)
                if 0.9 < ratio < 1.1 and not pilot:
                    ratio = pair(True)
                margins.append(ratio - 1)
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
