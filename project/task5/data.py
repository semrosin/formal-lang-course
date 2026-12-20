"""Read only relevant labels without changing vertex indices or dimensions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project.graph_lib import get_graph_info

CACHE = Path(".cache/task5-v5")
LABELS = {
    "sunflow": ("assign", "alloc"),
    "enzyme": ("broaderTransitive", "type"),
    "x264_field_sensitive_alias": ("a", "d"),
    "xz": ("a", "call_91"),
    "scikit-learn": ("wasDerivedFrom", "wasGeneratedBy"),
    "jiaozi": ("eps", "vpsh_1"),
    "unigraph_2": ("interacts_with", "participate_in"),
    "init": ("a", "d"),
    "yago2s": ("isLocatedIn", "wasBornIn"),
}
TEMPLATES = ["a | b", "(a | b) a", "a a*", "(a | b) a*"]


def most_frequent(counts):
    """Resolve equal frequencies by label name, independent of file order."""
    return sorted(counts, key=lambda k: (-counts[k], k))[:2]


def prepare():
    index = json.loads(Path(".cache/task5.json").read_text(encoding="utf8"))
    CACHE.mkdir(exist_ok=True)
    stats = []
    if len({index[name]["category"] for name in LABELS}) != 9:
        raise ValueError("Expected nine distinct FLPQ categories")
    for name, labels in LABELS.items():
        entry = index[name]
        path = Path(entry["path"])
        n, m, available = get_graph_info(name, mtx_dir=path)
        if (
            n < 10000
            or (n, m) != (entry["n"], entry["m"])
            or not set(labels) <= available
        ):
            raise ValueError((name, n, m, entry))
        counts = {}
        for label in sorted(available):
            with (path / (label + ".mtx")).open() as f:
                counts[label] = int(
                    next(line for line in f if not line.startswith("%")).split()[-1]
                )
        ranking = sorted(counts, key=lambda k: (-counts[k], k))
        if len(set(labels)) != 2:
            raise ValueError(f"{name}: two distinct labels required")
        stats.append(
            {
                "graph": name,
                "category": entry["category"],
                "vertices": n,
                "edges": m,
                "sha256": entry["sha256"],
                "a": labels[0],
                "b": labels[1],
                "frequencies": json.dumps(counts),
                "rank_a": ranking.index(labels[0]) + 1,
                "rank_b": ranking.index(labels[1]) + 1,
            }
        )
        print(name, n, m, flush=True)
        edges = []
        for label in labels:
            e = np.empty((counts[label], 2), dtype=np.int32)
            pos = 0
            for part in pd.read_csv(
                path / (label + ".mtx"),
                sep=r"\s+",
                skiprows=3,
                header=None,
                dtype=np.int32,
                chunksize=500000,
            ):
                e[pos : pos + len(part)] = part.values
                pos += len(part)
            if pos != counts[label] or e.min() < 0 or e.max() >= n:
                raise ValueError(f"Invalid edges for {name}/{label}")
            edges.append(e)
        adj = matrix(n, edges[0])
        stats[-1]["extends_a"] = has_extension(adj, adj)
        stats[-1]["eligible_a"] = int(np.count_nonzero(np.diff(adj.indptr)))
        stats[-1]["eligible_ab"] = int(np.union1d(edges[0][:, 0], edges[1][:, 0]).size)
        del adj
        np.savez(CACHE / (name + ".npz"), n=n, a=edges[0], b=edges[1])
    pd.DataFrame(stats).to_csv(CACHE / "graphs.csv", index=False)


def matrix(n, edges):
    return csr_matrix((np.ones(len(edges), bool), edges.T), shape=(n, n))


def has_extension(adj, direct):
    """Look for a witness u-a-v-a-w outside direct, without forming A squared."""
    for u in np.flatnonzero(np.diff(adj.indptr)):
        targets = direct.indices[direct.indptr[u] : direct.indptr[u + 1]]
        for v in adj.indices[adj.indptr[u] : adj.indptr[u + 1]]:
            for w in adj.indices[adj.indptr[v] : adj.indptr[v + 1]]:
                if w not in targets:
                    return True
    return False


def load(name):
    with np.load(CACHE / (name + ".npz")) as z:
        n = int(z["n"])
        return n, {key: matrix(n, z[key]) for key in "ab"}


if __name__ == "__main__":
    prepare()
