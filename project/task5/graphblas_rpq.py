"""Boolean RPQ kernels using SuiteSparse:GraphBLAS, with explicit storage."""

import graphblas as gb
import numpy as np

from project.msbfs_rpq import transitions

gb.init("suitesparse", blocking=True)
gb.ss.config["nthreads"] = 1
LOR = gb.binary.lor
PRODUCT = gb.semiring.lor_land


def layout(matrix, fmt):
    config = matrix.ss.config
    config["format"] = "by_row" if fmt.endswith("csr") else "by_col"
    config["sparsity_control"] = {
        "hypersparse" if fmt.startswith("hyper") else "sparse"
    }
    return matrix


def empty(rows, cols, fmt):
    return layout(gb.Matrix(bool, rows, cols), fmt)


def convert(matrices, fmt):
    return {
        key: layout(gb.io.from_scipy_sparse(value), fmt)
        for key, value in matrices.items()
    }


def tensor(dfa, matrices, n, fmt):
    size = n * dfa.states_count
    closure = empty(size, size, fmt)
    for symbol, step in dfa.matrices.items():
        if symbol in matrices:
            a = gb.io.from_scipy_sparse(step)
            closure(accum=LOR) << a.kronecker(matrices[symbol], gb.binary.land)
    while True:
        before = closure.nvals
        closure(accum=LOR) << closure.mxm(closure, PRODUCT)
        if closure.nvals == before:
            break
    result = empty(n, n, fmt)
    if dfa.start_states & dfa.final_states:
        indices = np.arange(n)
        result << gb.Matrix.from_coo(indices, indices, True, nrows=n, ncols=n)
    for i in dfa.start_states:
        for j in dfa.final_states:
            result(accum=LOR) << closure[i * n : (i + 1) * n, j * n : (j + 1) * n]
    return result


def bfs(dfa, matrices, n, starts, fmt, block):
    if block < 1:
        raise ValueError("Block size must be positive")
    steps = transitions(dfa, matrices)
    if len(starts) <= block:
        return _walk(dfa, steps, matrices, n, starts, fmt)
    # Write disjoint row ranges immediately, without retaining N pointers per block.
    result = empty(len(starts), n, fmt)
    for offset in range(0, len(starts), block):
        part = starts[offset : offset + block]
        result[offset : offset + len(part), :] << _walk(
            dfa, steps, matrices, n, part, fmt
        )
    return result


def _walk(dfa, steps, matrices, n, starts, fmt):
    def buffer():
        return empty(len(starts), n, fmt)

    visited = {}
    if dfa.start_states & (dfa.final_states | {v for _, v, _ in steps}):
        for state in dfa.start_states:
            visited[state] = layout(
                gb.Matrix.from_coo(
                    np.arange(len(starts)), starts, True, nrows=len(starts), ncols=n
                ),
                fmt,
            )
    front, spare = {}, {}
    first = True
    while first or front:
        targets = set()
        for u, v, label in steps:
            if first and u in dfa.start_states:
                expr = matrices[label][starts, :]
            elif u in front and front[u].nvals:
                expr = front[u].mxm(matrices[label], PRODUCT)
            else:
                continue
            if v not in targets:
                if v not in spare:
                    spare[v] = buffer()
                else:
                    spare[v].clear()
                if v not in visited:
                    visited[v] = buffer()
                targets.add(v)
            # Structural complement prevents revisiting pairs, including
            # when several transitions share a destination in this layer.
            spare[v](~visited[v].S, accum=LOR) << expr
        first = False
        active = False
        for v in targets:
            if spare[v].nvals:
                visited[v](accum=LOR) << spare[v]
                active = True
        if not active:
            break
        for v in spare.keys() - targets:
            spare[v].clear()
        front, spare = spare, front
    result = buffer()
    for v in dfa.final_states & visited.keys():
        result(accum=LOR) << visited[v]
    return result
