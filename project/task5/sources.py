"""Executed only in the isolated FLPQ environment."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def sample(population, k, seed, generate_multiple_source):
    """Draw a single uniform sample of ranks over the candidate vertices."""
    if k == population:
        return np.arange(k, dtype=np.int32)
    if k == 0:
        return np.empty(0, dtype=np.int32)
    view = SimpleNamespace(nodes=range(population), number_of_nodes=lambda: population)
    result = np.fromiter(
        generate_multiple_source(view, k, seed=seed), dtype=np.int32, count=k
    )
    result.sort()
    return result


if __name__ == "__main__":
    from flpq_data import generate_multiple_source

    logging.disable(logging.INFO)
    n, seed = map(int, sys.argv[1:3])
    for k in map(int, sys.argv[4:]):
        result = sample(n, k, seed, generate_multiple_source)
        dest = Path(sys.argv[3]) / f"sample-{n}-{k}-{seed}.npy"
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, result)
        tmp.replace(dest)
        del result
