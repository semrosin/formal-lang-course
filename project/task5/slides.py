"""Generate the evidence for the Typst slides from a validated full series."""

import json

import matplotlib.pyplot as plt


def export(base, layout, points, thresholds, data):
    counts = {}
    for library, group in layout.groupby("library"):
        rows = []
        for task in ("Все пары", "MS-BFS 1%", "MS-BFS 100%"):
            frame = group[group.task == task]
            leaders = frame.loc[frame.winner != "неясно", "winner"].value_counts()
            best = "нет"
            if len(leaders):
                best = (
                    leaders.index[0]
                    if (leaders == leaders.max()).sum() == 1
                    else "ничья"
                )
            rows.append(
                [
                    task,
                    best,
                    int(leaders.max()) if len(leaders) else 0,
                    int((frame.winner == "неясно").sum()),
                ]
            )
        counts[library] = rows
    transitions = thresholds[thresholds.interval.str.contains("–")]
    plot_example(base, points)
    env = json.loads((data / "environment.json").read_text())
    report = {
        "hardware": f"{env['cpu']}, {env['ram'] / 2**30:.1f} ГиБ, SciPy {env['versions']['scipy']}",
        "ready": True,
        "counts": counts,
        "confirmed": int((transitions.population == "uniform").sum()),
        "eligible": int((transitions.population == "eligible").sum()),
        "intervals": transitions.to_dict(orient="records"),
    }
    (base / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def plot_example(base, points):
    """Show the boundary discussed in the talk on the completed xz Q3 series."""
    series = points.query(
        "graph == 'xz' and query == 3 and population == 'uniform'"
    ).sort_values("size")
    with plt.rc_context({"svg.hashsalt": "xz-q3", "font.size": 15}):
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        x = series["size"] / 1000
        ax.axhline(1, color="#555555", linestyle="--", linewidth=1.5)
        ax.fill_between(x, series.low, series.high, color="#b00000", alpha=0.25)
        ax.plot(x, series.ratio, color="#a00000", marker="o", markersize=5)
        ax.set(
            xlabel="Число стартовых вершин, тыс.",
            ylabel="Отношение времён",
            yscale="log",
        )
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(base / "ratio.svg", metadata={"Date": None})
        plt.close(fig)
