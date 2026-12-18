"""Project the two relevant labels, retaining the original vertex mapping."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project.graph_lib import get_graph_info

CACHE = Path(".cache/task5")
LABELS = {
    "sunflow": ("assign", "alloc"),
    "enzyme": ("broaderTransitive", "type"),
    "x264_field_sensitive_alias": ("a", "d"),
    "xz": ("a", "call_91"),
    "scikit-learn": ("wasDerivedFrom", "wasGeneratedBy"),
    "jiaozi": ("vpsh_3", "eps"),
    "unigraph_2": ("interacts_with", "participate_in"),
    "init": ("a", "d"),
    "yago2s": ("isLocatedIn", "wasBornIn"),
}
TEMPLATES = ["a | b", "(a | b) a", "b a*", "(a | b) a*"]


def prepare():
    index = json.loads(Path(".cache/task5.json").read_text(encoding="utf8"))
    CACHE.mkdir(exist_ok=True)
    stats = []
    for name, labels in LABELS.items():
        entry = index[name]
        path = Path(entry["path"])
        n, m, available = get_graph_info(name, mtx_dir=path)
        if (n, m) != (entry["n"], entry["m"]) or not set(labels) <= available:
            raise ValueError((name, n, m, entry))
        counts = {}
        for label in sorted(available):
            with (path / (label + ".mtx")).open() as f:
                counts[label] = int(
                    next(line for line in f if not line.startswith("%")).split()[-1]
                )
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
            }
        )
        print(name, n, m, flush=True)
        edges = [
            pd.read_csv(
                path / (label + ".mtx"),
                sep=r"\s+",
                skiprows=3,
                header=None,
                dtype=np.int32,
            ).values
            for label in labels
        ]
        ids = np.unique(np.concatenate(edges))
        if ids.min() < 0 or ids.max() >= n:
            raise ValueError(name)
        np.savez(
            CACHE / (name + ".npz"),
            ids=ids,
            n=n,
            **{
                key: np.searchsorted(ids, e).astype(np.int32)
                for key, e in zip("ab", edges)
            },
        )
    pd.DataFrame(stats).to_csv(CACHE / "graphs.csv", index=False)


def load(name):
    with np.load(CACHE / (name + ".npz")) as z:
        ids = z["ids"]
        mats = {}
        for key in "ab":
            edges = z[key]
            mats[key] = csr_matrix(
                (np.ones(len(edges), bool), edges.T), shape=(len(ids), len(ids))
            )
        return int(z["n"]), ids, mats


if __name__ == "__main__":
    prepare()
