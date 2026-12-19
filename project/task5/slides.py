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
    uniform = points[points.population == "uniform"]
    # Show the largest measured benefit of all pairs. Keep all queries in the notebook.
    peak = uniform.loc[uniform.ratio.idxmax()]
    series = uniform[
        (uniform.graph == peak.graph) & (uniform["query"] == peak["query"])
    ]
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    ax.axhline(1, color="#102e48", linestyle="--")
    ax.fill_between(
        series["size"], series.low, series.high, color="#00756b", alpha=0.22
    )
    ax.plot(series["size"], series.ratio, marker="o", color="#00756b")
    ax.set_xlabel("Число стартов", fontsize=16)
    ax.set_ylabel("Отношение времени", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(base / "ratio.svg")
    plt.close(fig)
    env = json.loads((base / "results-v3/environment.json").read_text())
    report = {
        "hardware": f"{env['cpu']}, {env['ram'] / 2**30:.1f} ГиБ, SciPy {env['versions']['scipy']}",
        "ready": True,
        "counts": counts,
        "case": f"{peak.graph} Q{peak['query']}",
        "confirmed": int((transitions.population == "uniform").sum()),
        "eligible": int((transitions.population == "eligible").sum()),
        "intervals": transitions.to_dict(orient="records"),
    }
    (base / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
