"""Isolate each variant so peak RSS includes the same setup and reference."""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median


def measure(name, masked):
    import psutil

    from project.adjacency_matrix_fa import AdjacencyMatrixFA, tensor_matrix
    from project.task2 import regex_to_dfa

    from . import graphblas_rpq as gb
    from .data import TEMPLATES, load

    n, matrices = load(name)
    dfa = AdjacencyMatrixFA(regex_to_dfa(TEMPLATES[2]))
    expected = tensor_matrix(dfa, matrices, n)
    graph = gb.convert(matrices, "csr")
    values = []
    for i in range(11):
        start = time.perf_counter_ns()
        answer = gb.tensor(dfa, graph, n, "csr", masked=masked)
        elapsed = time.perf_counter_ns() - start
        if (gb.gb.io.to_scipy_sparse(answer, format="csr") != expected).nnz:
            raise ValueError("Closure mismatch")
        del answer
        if i:
            values.append(elapsed)
    if os.name == "nt":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print(name, masked, median(values) / 1e6, peak / 2**20, flush=True)
    with Path("experiments/task5/closure-local.csv").open("a", newline="") as out:
        writer = csv.writer(out)
        for i, ns in enumerate(values):
            writer.writerow([name, masked, i, ns, peak, expected.nnz])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1], sys.argv[2] == "1")
    else:
        path = Path("experiments/task5/closure-local.csv")
        with path.open("x") as out:
            print("graph,masked,repeat,ns,peak_bytes,pairs", file=out)
        for i, name in enumerate(("xz", "jiaozi", "init", "yago2s")):
            for variant in (i % 2, 1 - i % 2):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "project.task5.closure_check",
                        name,
                        str(variant),
                    ],
                    check=True,
                )
