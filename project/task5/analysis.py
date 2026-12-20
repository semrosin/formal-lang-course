"""Descriptive statistics and conservative comparisons for RPQ measurements."""

import numpy as np
import pandas as pd
from scipy.stats import binom, normaltest, shapiro

KEYS = [
    "graph",
    "query",
    "stage",
    "population",
    "size",
    "seed",
    "algorithm",
    "matrix",
    "frontier",
]
CASE = ["graph", "query"]
POINT = [*CASE, "population", "size"]


def summarize(raw, repeats=40):
    """Distribution-free two-sided interval for the median via order statistics."""
    from .benchmark import SEED

    if not raw.seed.eq(SEED).all():
        raise ValueError("Unexpected seed")
    series = raw.groupby(KEYS)
    if (
        raw.empty
        or (raw.ns <= 0).any()
        or raw.duplicated(KEYS + ["repeat"]).any()
        or not (series.size() == repeats).all()
        or (series[["productive", "pairs"]].nunique() != 1).any().any()
    ):
        raise ValueError("Missing or repeated measurements")
    if raw[KEYS].isna().any().any() or not raw["repeat"].between(0, repeats - 1).all():
        raise ValueError("Invalid series identifiers")
    if not (
        (raw.productive >= 0)
        & (raw.productive <= raw["size"])
        & (raw.productive <= raw.pairs)
    ).all():
        raise ValueError("Invalid source counts")
    data = raw.sort_values(KEYS + ["ns"])
    values = data.ns.to_numpy().reshape(-1, repeats) / 1e6
    # P(X <= k-1) <= .025, X ~ Binomial(repeats, .5)
    k = int(binom.ppf(0.025, repeats, 0.5))
    result = (
        data.iloc[::repeats][KEYS + ["productive", "pairs"]]
        .reset_index(drop=True)
        .copy()
    )
    result["ms"] = np.median(values, axis=1)
    result["mean"] = values.mean(axis=1)
    result["sd"] = values.std(axis=1, ddof=1)
    result["cv"] = result.sd / result["mean"]
    result["lo"] = values[:, k - 1]
    result["hi"] = values[:, -k]
    result["shapiro_p"] = shapiro(values, axis=1).pvalue
    result["normaltest_p"] = normaltest(values, axis=1).pvalue
    q1, q3 = np.quantile(values, [0.25, 0.75], axis=1)
    delta = 1.5 * (q3 - q1)
    result["outliers"] = (
        (values < (q1 - delta)[:, None]) | (values > (q3 + delta)[:, None])
    ).sum(axis=1)
    return result


def formats(summary):
    """Rank the layouts of each library independently, including mixed orientations."""
    from .benchmark import GB, SCIPY

    runs = summary.query("stage=='format'").copy()
    runs["library"] = np.where(runs.matrix.isin(GB), "GraphBLAS", "SciPy")
    sizes = runs[runs.algorithm == "tensor"].groupby(CASE)["size"].first()
    rows = []
    for key, frame in runs.groupby(CASE + ["algorithm", "size"]):
        graph, q, algo, size = key
        for library, fmts in [("SciPy", SCIPY), ("GraphBLAS", GB)]:
            ranked = frame[frame.library == library].sort_values("ms").copy()
            required = {
                (f, g) for f in fmts for g in (("-",) if algo == "tensor" else fmts)
            }
            if (
                len(ranked) != len(required)
                or set(zip(ranked.matrix, ranked.frontier)) != required
            ):
                raise ValueError(f"Incomplete format comparison: {key}, {library}")
            best = ranked.iloc[0]
            layout = best.matrix.removeprefix("gb-").upper()
            if algo == "bfs":
                layout += "/" + best.frontier.removeprefix("gb-").upper()
            winner = layout if best.hi < ranked.iloc[1:].lo.min() else "неясно"
            task = (
                "Все пары"
                if algo == "tensor"
                else ("MS-BFS 100%" if size == sizes.loc[(graph, q)] else "MS-BFS 1%")
            )
            rows.append((*key, library, task, layout, winner))
    return pd.DataFrame(
        rows,
        columns=CASE + ["algorithm", "size", "library", "task", "fastest", "winner"],
    )


def selections(summary):
    """Use the same tie order as the benchmark, independently for each algorithm."""
    from .benchmark import FORMATS, LAYOUTS

    rows = []
    for key, frame in summary[summary.stage == "format"].groupby(CASE):
        tensor = frame[frame.algorithm == "tensor"]
        bfs = frame[frame.algorithm == "bfs"]
        n = int(tensor["size"].iloc[0])
        if set(bfs["size"]) != {max(1, n // 100), n}:
            raise ValueError(f"Missing BFS endpoint for {key}")
        if set(tensor.matrix) != set(FORMATS) or len(tensor) != len(FORMATS):
            raise ValueError(f"Incomplete tensor comparison for {key}")
        for _, endpoint in bfs.groupby("size"):
            if len(endpoint) != len(LAYOUTS) or set(
                zip(endpoint.matrix, endpoint.frontier)
            ) != set(LAYOUTS):
                raise ValueError(f"Incomplete BFS comparison for {key}")
        times = tensor.set_index("matrix").ms.to_dict()
        scores = bfs.groupby(["matrix", "frontier"]).ms.prod().to_dict()
        rows.append((*key, min(FORMATS, key=times.get), *min(LAYOUTS, key=scores.get)))
    return pd.DataFrame(rows, columns=CASE + ["tensor", "matrix", "frontier"])


def compare(summary):
    """Pair the selected algorithms, reusing identical format-stage inputs."""
    tensors = summary.query("algorithm=='tensor'").set_index(CASE + ["matrix"])
    cols = ["ms", "lo", "hi"]
    scales = summary.query("stage=='scale'")
    idx = POINT + ["seed"]
    direct = scales[scales.algorithm == "bfs"]
    if ((summary.stage == "format") & (summary.algorithm == "bfs")).any():
        choices = selections(summary)
        endpoints = summary.query("stage=='format' and algorithm=='bfs'").merge(
            choices, on=CASE + ["matrix", "frontier"], validate="many_to_one"
        )
        endpoints = endpoints.merge(
            scales.loc[scales.algorithm == "filter", idx], on=idx, validate="one_to_one"
        )
        direct = pd.concat([direct, endpoints], ignore_index=True)
        checked = direct.merge(
            choices[CASE + ["matrix", "frontier"]],
            on=CASE + ["matrix", "frontier"],
            validate="many_to_one",
        )
        if len(checked) != len(direct):
            raise ValueError("BFS layout changed")
        filters = scales[scales.algorithm == "filter"].merge(
            choices[CASE + ["tensor"]], on=CASE
        )
        if not filters.matrix.equals(filters.tensor):
            raise ValueError("All-pairs layout changed")
    bfs = direct.set_index(idx).sort_index()
    filt = scales.query("algorithm=='filter'").set_index(idx).sort_index()
    if (
        not bfs.index.is_unique
        or not bfs.index.equals(filt.index)
        or not bfs.pairs.equals(filt.pairs)
        or not bfs.productive.equals(filt.productive)
    ):
        raise ValueError("Unpaired answers")
    out = (
        filt.reset_index()
        .join(
            tensors[cols].add_prefix("tensor_"),
            on=CASE + ["matrix"],
            validate="many_to_one",
        )
        .set_index(idx)
    )
    for c in cols:
        out["all_" + c] = out["tensor_" + c] + out[c]
        out["bfs_" + c] = bfs[c]
    out["ratio"] = out.bfs_ms / out.all_ms
    out["low"] = out.bfs_lo / out.all_hi
    out["high"] = out.bfs_hi / out.all_lo
    out["no_copy_ratio"] = out.bfs_ms / out.tensor_ms
    if out.low.isna().any():
        raise ValueError("Missing tensor time")
    points = out.reset_index()[
        POINT + ["ratio", "low", "high", "productive", "pairs"]
    ].copy()
    points["winner"] = np.select(
        [points.low > 1, points.high < 1],
        ["Все пары", "MS-BFS"],
        default="неясно",
    )
    return out.reset_index(), points


def transitions(points):
    """Report only stable wins with a preceding confirmed opposite result."""
    rows = []
    for key, frame in points.groupby(POINT[:-1]):
        frame = frame.sort_values("size")
        wins = frame[frame.winner == "Все пары"]
        before = frame[frame.winner == "MS-BFS"]
        if wins.empty:
            label = "нет подтверждения"
        elif before.empty:
            label = "нет нижней границы"
        elif before["size"].max() >= wins["size"].min():
            label = "немонотонно"
        else:
            label = f"{before['size'].max()}–{wins['size'].min()}"
        rows.append((*key, label))
    return pd.DataFrame(rows, columns=[*POINT[:-1], "interval"])


def pilot_summary(directory):
    """Estimate timed work, excluding checks, setup and adaptive midpoints."""
    import json

    from .benchmark import sizes_for

    config = json.loads((directory / "config.json").read_text())
    if config["profile"] != "pilot" or config["version"] != 5 or config["seed"] != 67:
        raise ValueError("Expected v5 pilot")
    runs = pd.read_csv(directory / "measurements.csv")
    if (
        not runs.seed.eq(config["seed"]).all()
        or runs.duplicated(KEYS).any()
        or (runs.ns <= 0).any()
    ):
        raise ValueError("Invalid pilot measurements")
    metadata = json.loads((directory / "profiles.json").read_text())
    runs["job"] = runs.graph + " Q" + runs["query"].astype(str)
    runs = runs[runs.job.isin(config["done"])].copy()
    runs["ms"] = runs.ns / 1e6
    runs["lo"] = runs["ms"]
    runs["hi"] = runs["ms"]
    trials, _ = compare(runs)
    costs = runs[runs.stage == "format"].groupby(CASE).ms.sum()
    estimates = []
    for key, group in trials.groupby(CASE):
        job = f"{key[0]} Q{key[1]}"
        if set(group.population) != {"uniform", "eligible"}:
            raise ValueError(f"Incomplete pilot: {job}")
        scale = 0
        for pop, frame in group.groupby("population"):
            frame = frame.sort_values("size")
            total = int(frame["size"].max())
            if set(frame["size"]) != {1, total} or (
                pop == "uniform" and total != metadata[job]["vertices"]
            ):
                raise ValueError(f"Missing pilot endpoint: {job} {pop}")
            sizes = sizes_for(total, False)
            # Approximate intermediate costs by linear interpolation of pilot endpoints.
            scale += np.interp(sizes, frame["size"], frame.ms).sum()
            if pop == "uniform":
                sizes = [k for k in sizes if k not in (max(1, total // 100), total)]
            scale += np.interp(sizes, frame["size"], frame.bfs_ms).sum()
        estimates.append(
            (
                *key,
                metadata[job]["pairs"],
                metadata[job]["answer_sha256"],
                costs[key] / 1000,
                scale / 1000,
            )
        )
    result = pd.DataFrame(
        estimates, columns=CASE + ["pairs", "digest", "formats_s", "scale_s"]
    )
    if (
        len(result) != len(config["done"])
        or result.duplicated(["graph", "digest"]).any()
        or (result.pairs == 0).any()
    ):
        raise ValueError("Incomplete, duplicate or empty pilot answers")
    return result.merge(selections(runs), on=CASE, validate="one_to_one")
