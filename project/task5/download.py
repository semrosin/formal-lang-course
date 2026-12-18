"""Run with the isolated FLPQ interpreter."""

import json
from pathlib import Path

import flpq_data as f

names = "sunflow enzyme x264_field_sensitive_alias xz scikit-learn jiaozi unigraph_2 init yago2s"
if __name__ == "__main__":
    index = {}
    for name in names.split():
        info = f.graph_info(name)
        index[name] = {
            "path": str(f.graph_dir(name) / "graph"),
            "category": info.category,
            "n": info.num_nodes,
            "m": info.num_edges,
            "sha256": info.sha256,
        }
    Path(".cache/task5.json").write_text(json.dumps(index), encoding="utf8")
