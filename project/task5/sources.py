"""Executed only in the isolated FLPQ environment."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def sample(population, k, seed, generate_multiple_source):
    """Sample ranks uniformly in bounded chunks using the course generator."""
    if k == population:
        return np.arange(k, dtype=np.int32)
    if k > population // 2:
        keep = np.ones(population, bool)
        keep[sample(population, population - k, seed, generate_multiple_source)] = False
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


if __name__ == "__main__":
    from flpq_data import generate_multiple_source

    logging.disable(logging.INFO)
    n, k, seed = map(int, sys.argv[1:4])
    result = sample(n, k, seed, generate_multiple_source)
    dest = Path(sys.argv[4])
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, result)
    tmp.replace(dest)
