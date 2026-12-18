"""Multiple-source BFS-based regular path queries."""

import numpy as np
from networkx import MultiDiGraph
from scipy.sparse import csr_matrix, vstack

from project.adjacency_matrix_fa import AdjacencyMatrixFA
from project.task2 import graph_to_nfa, regex_to_dfa

__all__: list[str] = ["ms_bfs_based_rpq"]


def ms_bfs_based_rpq(
    regex: str,
    graph: MultiDiGraph,
    start_nodes: set[int],
    final_nodes: set[int],
) -> set[tuple[int, int]]:
    """Return all ``(start, final)`` pairs accepted by ``regex``.

    A multiple-source BFS advances all start nodes simultaneously.
    A sparse frontier per DFA state avoids building repeated diagonal blocks.
    """
    dfa = AdjacencyMatrixFA(regex_to_dfa(regex))
    g = AdjacencyMatrixFA(graph_to_nfa(graph, start_nodes, final_nodes))
    starts = sorted(g.start_states)
    reached = bfs_matrix(dfa, g.matrices, g.states_count, np.asarray(starts, dtype=int))
    return {
        (g.index_to_state[starts[i]].value, g.index_to_state[j].value)
        for i, j in zip(*reached.nonzero())
        if j in g.final_states
    }


def bfs_matrix(
    dfa, matrices, n, starts, fmt="csr", front_fmt="csr", block=500000, profile=None
):
    """Return one row per source, with bounded temporary frontier sizes."""
    if len(starts) > block:
        # Avoid one N+1 column pointer array per block when stacking CSC.
        return vstack(
            [
                bfs_matrix(
                    dfa,
                    matrices,
                    n,
                    starts[i : i + block],
                    fmt,
                    front_fmt,
                    block,
                    profile,
                ).tocsr()
                for i in range(0, len(starts), block)
            ],
            format="csr",
        ).asformat(front_fmt)
    shape = (len(starts), n)
    empty = csr_matrix(shape, dtype=bool).asformat(front_fmt)
    initial = csr_matrix(
        (np.ones(len(starts), bool), (np.arange(len(starts)), starts)), shape=shape
    ).asformat(front_fmt)
    front = {q: initial for q in dfa.start_states}
    visited = front.copy()
    steps = [
        (u, v, matrices[label])
        for label, m in dfa.matrices.items()
        if label in matrices
        for u, v in zip(*m.nonzero())
    ]
    depth = 0
    while front:
        if profile is not None:
            depth += 1
            profile["depth"] = max(profile["depth"], depth)
            profile["peak_front"] = max(
                profile["peak_front"], sum(x.nnz for x in front.values())
            )
        candidates = {}
        for u, v, matrix in steps:
            if u in front:
                moved = (front[u] @ matrix).asformat(front_fmt)
                candidates[v] = candidates[v] + moved if v in candidates else moved
        front = {}
        for v, moved in candidates.items():
            seen = visited.get(v, empty)
            delta = moved - moved.multiply(seen)
            delta.eliminate_zeros()
            if delta.nnz:
                front[v] = delta
                visited[v] = seen + delta
    result = empty
    for v in dfa.final_states:
        if v in visited:
            result = result + visited[v]
    return result
