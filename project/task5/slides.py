"""Generate the evidence for the Typst slides from a validated full series."""

import json

import matplotlib.pyplot as plt


def export(base, layout, points, thresholds):
    counts = []
    for task, frame in layout.groupby("task"):
        counts.append(
            [
                task,
                *[
                    str(
                        int(
                            frame.winner.str.removeprefix("GB-").str.startswith(k).sum()
                        )
                    )
                    for k in ("CSR", "CSC", "HYPERCSR", "HYPERCSC", "неясно")
                ],
            ]
        )
    transitions = thresholds[thresholds.interval.str.contains("–")]
    plot_example(base, points)
    env = json.loads((base / "results-v3/environment.json").read_text())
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
            ylim=(-0.05, 2.4),
        )
        ax.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0,5", "1", "1,5", "2"])
        ax.text(1, 1.75, "Быстрее расчёт всех пар", color="#333333")
        ax.text(17, 0.45, "Быстрее MS-BFS", color="#333333")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(base / "ratio.svg", metadata={"Date": None})
        plt.close(fig)
