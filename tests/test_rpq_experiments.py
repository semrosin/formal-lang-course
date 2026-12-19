from random import Random

import networkx as nx
import numpy as np
import pytest

from project.adjacency_matrix_fa import AdjacencyMatrixFA, tensor_matrix
from project.graph_lib import get_graph_info
from project.msbfs_rpq import bfs_matrix
from project.task2 import graph_to_nfa, regex_to_dfa
from project.task5.data import TEMPLATES
from project.task5.sources import sample


@pytest.mark.parametrize("query", [*TEMPLATES, "a*", "z"])
@pytest.mark.parametrize("matrix", ["csr", "csc"])
@pytest.mark.parametrize("front", ["csr", "csc"])
def test_blocked_search(query, matrix, front):
    g = nx.MultiDiGraph()
    g.add_nodes_from(range(6))
    g.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 0)], label="a")
    g.add_edges_from([(0, 3), (4, 1)], label="b")
    dfa = AdjacencyMatrixFA(regex_to_dfa(query))
    graph = AdjacencyMatrixFA(graph_to_nfa(g, set(), set()))
    mats = {k: v.asformat(matrix) for k, v in graph.matrices.items()}
    closure = tensor_matrix(dfa, mats, 6, matrix)
    starts = np.array([5, 2, 0, 4])
    answer = bfs_matrix(dfa, mats, 6, starts, matrix, front, block=2)
    assert answer.format == front and closure.format == matrix
    assert (answer != closure[starts, :]).nnz == 0


@pytest.mark.parametrize(("n", "k"), [(5, 0), (100, 57), (500003, 7), (9, 9)])
def test_sampling(n, k):
    def draw(graph, count, seed):
        return set(Random(seed).sample(graph.nodes, count))

    values = sample(n, k, 42, draw)
    assert len(set(values)) == k
    assert np.all((0 <= values) & (values < n))
    np.testing.assert_array_equal(values, sample(n, k, 42, draw))


def test_metadata(tmp_path):
    for label in ["a", "b"]:
        (tmp_path / f"{label}.mtx").write_text(
            "%%MatrixMarket\n% comment\n10 10 1\n0 4\n"
        )
    assert get_graph_info("example", mtx_dir=tmp_path) == (10, 2, {"a", "b"})


def test_original_ids_and_isolated_sources(tmp_path, monkeypatch):
    from project.task5 import data

    monkeypatch.setattr(data, "CACHE", tmp_path)
    np.savez(tmp_path / "sample.npz", n=10001, a=[[7, 9000], [9000, 17]], b=[[17, 0]])
    n, mats = data.load("sample")
    assert mats["a"].shape == (10001, 10001)
    assert mats["a"][7, 9000]
    assert data.has_extension(mats["a"], mats["a"] + mats["b"])
    assert not data.has_extension(mats["b"], mats["b"])
    dfa = AdjacencyMatrixFA(regex_to_dfa("a a*"))
    result = bfs_matrix(dfa, mats, n, np.array([10000, 7, 23]))
    assert result.shape == (3, 10001)
    assert result.nnz == 2 and result[1, 17] and result[1, 9000]


def test_uncertain_comparisons():
    import pandas as pd

    from project.task5.analysis import compare, summarize, transitions
    from project.task5.benchmark import FIELDS

    rows = []
    for algo, stage, size, time in [
        ("tensor", "format", 100, 100),
        ("filter", "scale", 5, 2),
        ("bfs", "scale", 5, 60),
        ("filter", "scale", 10, 2),
        ("bfs", "scale", 10, 103),
        ("filter", "scale", 100, 2),
        ("bfs", "scale", 100, 150),
    ]:
        for i in range(40):
            rows.append(
                [
                    "g",
                    1,
                    stage,
                    "uniform",
                    size,
                    42,
                    algo,
                    "csr",
                    "-",
                    i,
                    time * 1000 + i,
                    1,
                    1,
                    1,
                ]
            )
    raw = pd.DataFrame(rows, columns=FIELDS)
    _, points = compare(summarize(raw))
    assert list(points.winner) == ["MS-BFS", "неясно", "Все пары"]
    assert transitions(points).interval.iloc[0] == "5–100"
    with pytest.raises(ValueError):
        summarize(raw.iloc[1:])


def test_block_budget():
    from project.msbfs_rpq import block_size

    n = 25_314_540
    assert block_size(n, n, n, 2, 8 * 2**30) == n
    assert 0 < block_size(n, n, n, 2, 2**30) < n
    assert block_size(n, 100, n, 2, 0) == 100


@pytest.mark.parametrize("query", [*TEMPLATES, "a*", "z", "(a | b)* a"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "hypercsr", "hypercsc"])
def test_graphblas(query, fmt):
    pytest.importorskip("graphblas")
    from project.task5 import graphblas_rpq as gb

    g = nx.MultiDiGraph()
    g.add_nodes_from(range(6))
    g.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 0)], label="a")
    g.add_edges_from([(0, 1), (0, 3), (4, 1)], label="b")
    dfa = AdjacencyMatrixFA(regex_to_dfa(query))
    mats = AdjacencyMatrixFA(graph_to_nfa(g, set(), set())).matrices
    reference = tensor_matrix(dfa, mats, 6)
    graph = gb.convert(mats, fmt)
    result = gb.tensor(dfa, graph, 6, fmt)
    assert (gb.gb.io.to_scipy_sparse(result, format="csr") != reference).nnz == 0
    starts = np.array([5, 2, 0, 4, 0])
    for block in (1, 2, 5):
        answer = gb.bfs(dfa, graph, 6, starts, fmt, block)
        assert answer.ss.format == fmt
        assert (
            gb.gb.io.to_scipy_sparse(answer, format="csr") != reference[starts, :]
        ).nnz == 0


def test_pilot_resume(tmp_path, monkeypatch):
    pytest.importorskip("graphblas")
    import csv

    from scipy.sparse import eye

    from project.task5 import benchmark as bench

    monkeypatch.setattr(
        bench,
        "load",
        lambda name: (10, {label: eye(10, format="csr", dtype=bool) for label in "ab"}),
    )
    monkeypatch.setattr(bench, "sources", lambda n, k, seed: np.arange(k))
    path = tmp_path / "measurements.csv"
    path.write_text(",".join(bench.FIELDS) + "\n")
    assert bench.benchmark(tmp_path, "fixture", 3, True) == 10
    before = path.read_bytes()
    bench.benchmark(tmp_path, "fixture", 3, True)
    assert path.read_bytes() == before
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {
        (r["matrix"], r["frontier"]) for r in rows if r["algorithm"] == "bfs"
    } == set(bench.LAYOUTS)
    assert {r["matrix"] for r in rows if r["algorithm"] == "tensor"} == set(
        bench.FORMATS
    )


def test_mixed_conversion_once_per_query(monkeypatch):
    from scipy.sparse import csr_matrix

    matrix = csr_matrix(np.roll(np.eye(6, dtype=bool), 1, axis=1))
    original = csr_matrix.tocsc
    conversions = []

    def record(self, *args, **kwargs):
        if self is matrix:
            conversions.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "tocsc", record)
    dfa = AdjacencyMatrixFA(regex_to_dfa("a a*"))
    result = bfs_matrix(dfa, {"a": matrix}, 6, np.arange(6), "csr", "csc", block=2)
    assert result.nnz == 36 and len(conversions) == 1
