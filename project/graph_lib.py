import pathlib
from typing import Any, NamedTuple

import cfpq_data
import networkx as nx
import pydot


class GraphInfo(NamedTuple):
    """Graph statistics with named fields and tuple unpacking support."""

    number_of_vertices: int
    number_of_edges: int
    labels: set[str]


def get_graph_info(
    graph_name: str, *, mtx_dir: pathlib.Path | None = None
) -> GraphInfo:
    """Read FLPQ label statistics from headers without constructing a multigraph."""
    if mtx_dir is not None:
        sizes, counts = set(), {}
        for file in sorted(mtx_dir.glob("*.mtx")):
            with file.open() as stream:
                header = next(line for line in stream if not line.startswith("%"))
            rows, cols, nnz = map(int, header.split())
            sizes.update((rows, cols))
            counts[file.stem] = nnz
        if len(sizes) != 1:
            raise ValueError(f"Missing or inconsistent matrices for {graph_name}")
        return GraphInfo(sizes.pop(), sum(counts.values()), set(counts))
    graph = cfpq_data.graph_from_csv(cfpq_data.download(graph_name))
    labels = set(nx.get_edge_attributes(graph, "label").values())
    return GraphInfo(graph.number_of_nodes(), graph.number_of_edges(), labels)


def save_two_cycles_graph(
    n: int,
    m: int,
    common_node: Any,
    labels: tuple[str, str],
    path: str | pathlib.Path,
) -> nx.MultiDiGraph:
    graph = cfpq_data.labeled_two_cycles_graph(
        n, m, common_node=common_node, labels=labels
    )

    dot_graph = pydot.Dot(graph_type="digraph")
    for node in graph.nodes:
        dot_graph.add_node(pydot.Node(str(node)))
    for source, target, label in graph.edges(data="label"):
        dot_graph.add_edge(pydot.Edge(str(source), str(target), label=label))

    dot_graph.write_raw(str(path))
    return graph
