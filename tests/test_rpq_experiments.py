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
def test_search(query, matrix, front):
    g = nx.MultiDiGraph()
    g.add_nodes_from(range(6))
    g.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 0)], label="a")
    g.add_edges_from([(0, 3), (4, 1)], label="b")
    dfa = AdjacencyMatrixFA(regex_to_dfa(query))
    graph = AdjacencyMatrixFA(graph_to_nfa(g, set(), set()))
    mats = {k: v.asformat(matrix) for k, v in graph.matrices.items()}
    closure = tensor_matrix(dfa, mats, 6, matrix)
    starts = np.array([5, 2, 0, 4])
    answer = bfs_matrix(dfa, mats, 6, starts, matrix, front)
    assert answer.format == front and closure.format == matrix
    assert (answer != closure[starts, :]).nnz == 0


@pytest.mark.parametrize(("n", "k"), [(5, 0), (100, 57), (500003, 7), (9, 9)])
def test_sampling(n, k):
    def draw(graph, count, seed):
        return set(Random(seed).sample(graph.nodes, count))

    values = sample(n, k, 67, draw)
    assert len(set(values)) == k
    assert np.all((0 <= values) & (values < n))
    np.testing.assert_array_equal(values, sample(n, k, 67, draw))
    np.testing.assert_array_equal(values, sorted(Random(67).sample(range(n), k)))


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
                    67,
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
    _, direct = compare(summarize(raw))
    assert direct.winner.iloc[1] == "Все пары"
    assert transitions(direct).interval.iloc[0] == "5–10"
    with pytest.raises(ValueError):
        summarize(raw.iloc[1:])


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
    assert result.isequal(gb.tensor(dfa, graph, 6, fmt, masked=False))
    assert (gb.gb.io.to_scipy_sparse(result, format="csr") != reference).nnz == 0
    subset = np.array([5, 2, 0, 4, 0])
    for starts in (subset, subset[:1], np.arange(6)):
        answer = gb.bfs(dfa, graph, 6, starts, fmt)
        # SuiteSparse stores a single row in ordinary CSR even with hyper control.
        actual = "csr" if len(starts) == 1 and fmt == "hypercsr" else fmt
        assert answer.ss.format == actual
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
    import pandas as pd

    from project.task5.analysis import compare, formats, selections

    summary = pd.read_csv(path)
    summary["lo"] = summary["hi"] = summary["ms"] = summary.ns / 1e6
    assert len(formats(summary)) == 6
    assert len(selections(summary)) == 1
    assert len(compare(summary)[1]) == 4
    import json

    from project.task5.analysis import pilot_summary

    (tmp_path / "config.json").write_text(
        json.dumps(
            {"profile": "pilot", "version": 5, "seed": 67, "done": ["fixture Q3"]}
        )
    )
    pilot = pilot_summary(tmp_path)
    assert len(pilot) == 1 and pilot.formats_s.iloc[0] > 0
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
    result = bfs_matrix(dfa, {"a": matrix}, 6, np.arange(6), "csr", "csc")
    assert result.nnz == 36 and len(conversions) == 1


def test_frequency_selection():
    import csv
    import json
    from pathlib import Path

    from project.task5.data import LABELS, most_frequent

    with Path("experiments/task5/archive-v3/graphs.csv").open() as stream:
        counts = {
            r["graph"]: json.loads(r["frequencies"]) for r in csv.DictReader(stream)
        }
    assert set(counts) == set(LABELS)
    for name, pair in LABELS.items():
        assert len(set(pair)) == 2 and set(pair) <= counts[name].keys()
    assert most_frequent({"z": 2, "c": 1, "a": 1}) == ["z", "a"]


def test_empty_query_is_measured(monkeypatch, tmp_path):
    pytest.importorskip("graphblas")
    import csv

    from scipy.sparse import csr_matrix

    from project.task5 import benchmark as bench

    m = csr_matrix(([True], ([0], [1])), shape=(3, 3))
    monkeypatch.setattr(bench, "load", lambda name: (3, {"a": m, "b": m}))
    monkeypatch.setattr(bench, "sources", lambda n, k, seed: np.arange(k))
    p = tmp_path / "measurements.csv"
    p.write_text(",".join(bench.FIELDS) + "\n")
    assert bench.benchmark(tmp_path, "fixture", 2, True) == 0
    with p.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(r["pairs"] == "0" for r in rows)


def test_two_stage_full_series(tmp_path, monkeypatch):
    pytest.importorskip("graphblas")
    import pandas as pd
    from scipy.sparse import eye

    from project.task5 import benchmark as bench
    from project.task5.analysis import compare, formats, selections, summarize

    monkeypatch.setattr(
        bench,
        "load",
        lambda _: (200, {key: eye(200, dtype=bool, format="csr") for key in "ab"}),
    )
    monkeypatch.setattr(bench, "sources", lambda n, k, seed: np.arange(k))
    path = tmp_path / "measurements.csv"
    path.write_text(",".join(bench.FIELDS) + "\n")
    bench.benchmark(tmp_path, "fixture", 1, False)
    raw = pd.read_csv(path)
    assert set(raw.seed) == {67}
    summary = summarize(raw)
    assert len(formats(summary)) == 6
    _, points = compare(summary)
    assert set(points[points.population == "uniform"]["size"]) >= set(
        bench.sizes_for(200, False)
    )
    assert (
        not raw.query("stage=='scale' and algorithm=='bfs' and population=='uniform'")[
            "size"
        ]
        .isin([2, 200])
        .any()
    )
    assert len(bench.LAYOUTS) == 20

    # A mixed pair can win even when it is only second at both endpoints.
    sample = summary[summary.stage == "format"].copy()
    sample["ms"] = 100.0
    sample.loc[(sample.algorithm == "tensor") & (sample.matrix == "gb-csr"), "ms"] = 1.0
    sample.loc[(sample.matrix == "csr") & (sample.frontier == "csc"), "ms"] = 3.0
    sample.loc[
        (sample.matrix == "gb-csc")
        & (sample.frontier == "gb-csc")
        & (sample["size"] == 2),
        "ms",
    ] = 1.0
    sample.loc[
        (sample.matrix == "gb-csr")
        & (sample.frontier == "gb-csr")
        & (sample["size"] == 200),
        "ms",
    ] = 1.0
    assert selections(sample).iloc[0].tolist()[2:] == ["gb-csr", "csr", "csc"]
    with pytest.raises(ValueError, match="BFS layout changed"):
        broken = summary.copy()
        broken.loc[
            broken.algorithm.eq("bfs") & broken.stage.eq("scale"), "frontier"
        ] = "unknown"
        compare(broken)
    with pytest.raises(ValueError, match="Incomplete"):
        formats(sample.iloc[1:])
