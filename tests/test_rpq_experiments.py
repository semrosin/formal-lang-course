import networkx as nx
import numpy as np
import pytest

from project.adjacency_matrix_fa import AdjacencyMatrixFA, tensor_matrix
from project.graph_lib import get_graph_info
from project.msbfs_rpq import bfs_matrix
from project.task2 import graph_to_nfa, regex_to_dfa
from project.task5.benchmark import sample
from project.task5.data import TEMPLATES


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
    values = sample(n, k, 42)
    assert len(set(values)) == k
    assert np.all((0 <= values) & (values < n))
    np.testing.assert_array_equal(values, sample(n, k, 42))


def test_metadata(tmp_path):
    for label in ["a", "b"]:
        (tmp_path / f"{label}.mtx").write_text(
            "%%MatrixMarket\n% comment\n10 10 1\n0 4\n"
        )
    assert get_graph_info("example", mtx_dir=tmp_path) == (10, 2, {"a", "b"})
