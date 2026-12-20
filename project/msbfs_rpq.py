"""Multiple-source BFS-based regular path queries."""

import numpy as np
from networkx import MultiDiGraph
from scipy.sparse import csr_matrix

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


def transitions(dfa, matrices):
    return [
        (u, v, label)
        for label, m in dfa.matrices.items()
        if label in matrices
        for u, v in zip(*m.nonzero())
    ]


def bfs_matrix(dfa, matrices, n, starts, fmt="csr", front_fmt="csr", profile=None):
    """Use one work format. Convert a mixed input only once per query."""
    steps = transitions(dfa, matrices)
    work = {
        label: matrices[label].asformat(front_fmt) for label in {s[2] for s in steps}
    }
    return _walk(dfa, steps, work, n, starts, front_fmt, profile)


def _walk(dfa, steps, work, n, starts, fmt, profile):
    shape = (len(starts), n)
    # The first frontier is a selection of rows of the identity. Slice
    # directly, retaining empty rows and the exact order of start vertices.
    visited = {}
    if dfa.start_states & (dfa.final_states | {v for _, v, _ in steps}):
        initial = csr_matrix(
            (np.ones(len(starts), bool), starts, np.arange(len(starts) + 1)),
            shape=shape,
        ).asformat(fmt)
        visited = {q: initial for q in dfa.start_states}
    front = {}
    depth = 0
    while depth == 0 or front:
        if profile is not None:
            profile["depth"] = max(profile["depth"], depth + 1)
            size = len(starts) if depth == 0 else sum(x.nnz for x in front.values())
            profile["peak_front"] = max(profile["peak_front"], size)
        candidates = {}
        for u, v, label in steps:
            if depth == 0 and u in dfa.start_states:
                moved = work[label][starts, :]
            elif u in front:
                moved = front[u] @ work[label]
            else:
                continue
            if moved.nnz:
                candidates[v] = candidates[v] + moved if v in candidates else moved
            del moved
        front = {}
        for v, moved in candidates.items():
            seen = visited.get(v)
            # Strict comparison on boolean matrices implements set difference.
            delta = moved if seen is None else moved > seen
            if delta.nnz:
                front[v] = delta
                visited[v] = delta if seen is None else seen + delta
        depth += 1
    result = None
    for v in dfa.final_states & visited.keys():
        result = visited[v] if result is None else result + visited[v]
    return result if result is not None else csr_matrix(shape, dtype=bool).asformat(fmt)
