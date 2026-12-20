"""Paired Q1 measurements with frequency-ranked labels. Keep v3 immutable."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from project.adjacency_matrix_fa import AdjacencyMatrixFA
from project.msbfs_rpq import bfs_matrix
from project.task2 import regex_to_dfa

from .benchmark import REPEATS, SEED, sources
from .data import TEMPLATES, matrix, most_frequent


def load_matrix(path, label, n, expected):
    edges = np.empty((expected, 2), dtype=np.int32)
    pos = 0
    for part in pd.read_csv(
        path / (label + ".mtx"),
        sep=r"\s+",
        skiprows=3,
        header=None,
        dtype=np.int32,
        chunksize=500000,
    ):
        edges[pos : pos + len(part)] = part.values
        pos += len(part)
    if pos != expected or edges.min() < 0 or edges.max() >= n:
        raise ValueError(label)
    return matrix(n, edges)


def run(row, path, writer):
    counts = json.loads(row["frequencies"])
    n = int(row["vertices"])
    k = max(1, n // 100)
    top = most_frequent(counts)
    original = [row["a"], row["b"]]
    labels = [top] if set(top) == set(original) else [top, original]
    dfa = AdjacencyMatrixFA(regex_to_dfa(TEMPLATES[0]))
    graphs = [
        {key: load_matrix(path, l, n, counts[l]) for key, l in zip("ab", pair)}
        for pair in labels
    ]
    seed = SEED
    starts = sources(n, k, seed)
    expected = [g["a"][starts, :] + g["b"][starts, :] for g in graphs]
    # Warm up both variants, then alternate measurement order.
    for repeat in range(-1, REPEATS):
        order = range(len(graphs))
        for i in reversed(order) if repeat % 2 else order:
            start = time.perf_counter_ns()
            answer = bfs_matrix(dfa, graphs[i], n, starts)
            ns = time.perf_counter_ns() - start
            if answer.shape != expected[i].shape or (answer != expected[i]).nnz:
                raise ValueError("Q1 mismatch")
            if repeat >= 0:
                writer.writerow(
                    [row["graph"], *labels[i], k, seed, repeat, ns, answer.nnz]
                )
            del answer


def main():
    index = json.loads(Path(".cache/task5.json").read_text(encoding="utf8"))
    output = Path("experiments/task5/frequency-local.csv")
    with (
        output.open("x", newline="") as out,
        (Path("experiments/task5/archive-v3/graphs.csv")).open() as graphs,
    ):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["graph", "a", "b", "size", "seed", "repeat", "ns", "pairs"])
        for row in csv.DictReader(graphs):
            print(row["graph"], flush=True)
            run(row, Path(index[row["graph"]]["path"]), writer)
            out.flush()


if __name__ == "__main__":
    main()
